#!/usr/bin/env bash
set -euo pipefail
B="$ADA_ROOT/release/lab/auto-bench"
WAIT_PID="${1:-24277}"
mkdir -p "$B/run-overnight"

echo "[$(date -Is)] Overnight orchestrator started (waiting for run-broad-f2fd PID $WAIT_PID)"
while ps -p "$WAIT_PID" >/dev/null 2>&1; do
  sleep 60
done
echo "[$(date -Is)] Previous sweep PID $WAIT_PID finished; starting manifest-overnight.json"

python3 "$B/autobench.py" "$B/manifest-overnight.json" --resume || echo "[$(date -Is)] autobench exited with status $?"
echo "[$(date -Is)] Generating ranked summary_report.md"
python3 "$B/summarize_overnight.py" || echo "[$(date -Is)] summarize_overnight exited with status $?"
echo "[$(date -Is)] Overnight orchestrator complete."
