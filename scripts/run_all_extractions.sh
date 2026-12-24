#!/usr/bin/env bash
# Run structured extraction for each Economic Survey PDF, one at a time.
# Each PDF gets its own log file in logs/
#
# Usage (lid-close safe, background run on macOS):
#   sudo pmset -a disablesleep 1   # run once before launching
#   nohup bash scripts/run_all_extractions.sh > logs/run_all.log 2>&1 &
#
# Pass --force to discard existing progress and re-extract from scratch:
#   nohup bash scripts/run_all_extractions.sh --force > logs/run_all.log 2>&1 &
#
# The script will re-enable sleep automatically when done (or on error/Ctrl-C).
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p logs

# Forward any flags (e.g. --force) through to the extract command.
EXTRA_ARGS="$*"

# --- Re-enable sleep on exit (normal, error, or signal) ---
cleanup() {
  echo "[$(date)] Re-enabling macOS sleep..."
  sudo pmset -a disablesleep 0 2>/dev/null || true
}
trap cleanup EXIT

PDFS=(
  echapter_2022.pdf
  echapter_2023.pdf
  echapter_2024.pdf
  echapter_2025.pdf
  echapter_2026.pdf
)

for pdf in "${PDFS[@]}"; do
  name="${pdf%.pdf}"
  log="logs/${name}_extraction.log"
  echo "========================================" | tee -a "$log"
  echo "[$(date)] Starting extraction: $pdf" | tee -a "$log"
  echo "========================================" | tee -a "$log"
  .venv/bin/python -m indian_portfolio_agent.cli.ingest extract --pdf "$pdf" ${EXTRA_ARGS:-} >> "$log" 2>&1
  echo "[$(date)] Finished: $pdf (exit=$?)" | tee -a "$log"
  echo "" | tee -a "$log"
done

echo "[$(date)] All PDFs done."
