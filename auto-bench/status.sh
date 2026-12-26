#!/usr/bin/env bash
set -euo pipefail
WORK="${1:-$ADA_ROOT/release/lab/auto-bench/run-tier1-pipe89}"
if [ -f "$WORK/pid" ]; then
  PID="$(cat "$WORK/pid")"
  if ps -p "$PID" >/dev/null 2>&1; then
    echo "Process: RUNNING (PID $PID)"
  else
    echo "Process: NOT RUNNING (last PID $PID)"
  fi
fi
if [ -f "$WORK/status.json" ]; then
  cat "$WORK/status.json"
else
  echo "No status.json yet at $WORK"
fi
if [ -f "$WORK/results/nsight_compare.csv" ]; then
  echo "=== nsight_compare.csv ==="
  cat "$WORK/results/nsight_compare.csv"
fi
if [ -f "$WORK/summary.csv" ]; then
  echo "=== summary.csv (tail 25) ==="
  tail -n 25 "$WORK/summary.csv"
fi
