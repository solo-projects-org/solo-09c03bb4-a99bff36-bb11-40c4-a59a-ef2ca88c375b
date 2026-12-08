#!/usr/bin/env bash
# One-command verification: unit/API tests, in-process full-batch alignment
# (<=1e-6), then a real uvicorn server checked over HTTP including the
# cross-block sample and the whole-step rollback.
#
# Usage:
#   bash run_checks.sh                 # uses `python3`
#   PY=/path/to/venv/bin/python bash run_checks.sh
#   PORT=8010 bash run_checks.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="${PY:-python3}"
PORT="${PORT:-8000}"
BASE_URL="http://127.0.0.1:${PORT}"
LOG="$ROOT/.uvicorn-check.log"

echo "==> [1/5] pytest (kernel fuzz + numeric edge cases + FastAPI tests)"
"$PY" -m pytest tests -q

echo; echo "==> [2/5] full-batch alignment via TestClient (loss + both grads <= 1e-6)"
"$PY" scripts/align_check.py

echo; echo "==> [3/5] numeric edge alignment (800-gap, tied 2**55) + overflow 422 rollback"
"$PY" scripts/edge_align_check.py

echo; echo "==> [4/5] launch uvicorn on ${BASE_URL}"
"$PY" -m uvicorn app.main:app --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
SRV_PID=$!
cleanup() {
  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
}
trap cleanup EXIT

UP=0
for _ in $(seq 1 90); do
  if curl -sf "$BASE_URL/health" >/dev/null 2>&1; then UP=1; break; fi
  sleep 0.5
done
if [ "$UP" -ne 1 ]; then
  echo "!! server did not become healthy; last log lines:"
  tail -40 "$LOG" || true
  exit 1
fi
echo "server healthy (pid $SRV_PID)"

echo; echo "==> [5/5] live HTTP checks: cross-block alignment + rollback + SGD"
BASE_URL="$BASE_URL" "$PY" scripts/live_check.py

echo; echo "==> ALL CHECKS PASSED"
