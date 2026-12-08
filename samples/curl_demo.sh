#!/usr/bin/env bash
# End-to-end API walkthrough with curl + jq.
#
# Prerequisites: the service is running, e.g.
#   docker compose up --build          # listens on http://localhost:8000
# or
#   PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
#
# Usage:  bash samples/curl_demo.sh [BASE_URL]
set -euo pipefail

BASE_URL="${1:-${BASE_URL:-http://localhost:8000}}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CROSS="$ROOT/samples/cross_block_request.json"
MISSING="$ROOT/samples/missing_positive_request.json"
GAP800="$ROOT/samples/edge_gap800_request.json"
TIED="$ROOT/samples/edge_tied_2p55_request.json"
OVERFLOW="$ROOT/samples/edge_update_overflow_request.json"

summary_jq='{ok, step, loss, loss_image_to_text, loss_text_to_image,
  score_cap, tile_count, pair_count, batch, learning_rate, sgd_applied,
  image_grad_max_abs: ([.image_tower.weight_grad[][] | if . < 0 then -. else . end] | max),
  text_grad_max_abs:  ([.text_tower.weight_grad[][]  | if . < 0 then -. else . end] | max)}'

echo "==> Base URL: $BASE_URL"
echo "==> Health"
curl -sS "$BASE_URL/health" | jq .

echo; echo "==> Reset both towers to the fixed initial weights"
curl -sS -X POST "$BASE_URL/v1/reset" | jq '{ok, step_count}'

echo; echo "==> Cross-block sample, score_cap=2 with learning_rate=0"
echo "    (6 images x 8 texts = 48 scores tiled into 1x2 blocks; 16 same-number"
echo "     positive pairs span blocks; lr=0 returns grads at the fixed init)"
jq '. + {learning_rate: 0}' "$CROSS" \
  | curl -sS -X POST "$BASE_URL/v1/train/step" -H 'Content-Type: application/json' --data @- \
  | jq "$summary_jq"

echo; echo "==> Same batch with score_cap=1 (one pairwise score live at a time;"
echo "    a row of 8 does not fit) -- numerically identical to the cap=2 call"
jq '. + {score_cap: 1, learning_rate: 0}' "$CROSS" \
  | curl -sS -X POST "$BASE_URL/v1/train/step" -H 'Content-Type: application/json' --data @- \
  | jq "$summary_jq"

echo; echo "==> One real joint SGD step at lr=0.05, cap=2 (weights are updated)"
jq '. + {score_cap: 2, learning_rate: 0.05}' "$CROSS" \
  | curl -sS -X POST "$BASE_URL/v1/train/step" -H 'Content-Type: application/json' --data @- \
  | jq "$summary_jq"

echo; echo "==> Reset again before the rollback demo"
curl -sS -X POST "$BASE_URL/v1/reset" | jq '{ok, step_count}'

echo; echo "==> Missing-positive sample -> HTTP 422 MISSING_POSITIVE (whole step"
echo "    rejected; weights and step counter stay at the reset state)"
BAD_RESP="$(mktemp)"
BAD_CODE="$(curl -sS -o "$BAD_RESP" -w '%{http_code}' -X POST "$BASE_URL/v1/train/step" \
  -H 'Content-Type: application/json' --data @"$MISSING")"
echo "HTTP_STATUS=$BAD_CODE"
jq '{error: .error}' "$BAD_RESP"
rm -f "$BAD_RESP"

echo; echo "==> State after rejection: step_count must be 0 and weights the fixed ones"
curl -sS "$BASE_URL/v1/state" | jq '{ok, step_count, config: .config}'

echo; echo "==> Next valid call after rollback still uses the original weights"
jq '. + {score_cap: 2, learning_rate: 0}' "$CROSS" \
  | curl -sS -X POST "$BASE_URL/v1/train/step" -H 'Content-Type: application/json' --data @- \
  | jq '{loss, score_cap, tile_count, step}'

echo; echo "==> Numeric edge case 1: negatives 800 points above positives (cap=1)"
echo "    Both directional losses must be 800 with finite gradients."
jq '. + {score_cap: 1, learning_rate: 0}' "$GAP800" \
  | curl -sS -X POST "$BASE_URL/v1/train/step" -H 'Content-Type: application/json' --data @- \
  | jq '{loss, loss_image_to_text, loss_text_to_image, tile_count,
         img_grad_max_abs: ([.image_tower.weight_grad[][] | if . < 0 then -. else . end] | max),
         txt_grad_max_abs: ([.text_tower.weight_grad[][] | if . < 0 then -. else . end] | max)}'

echo; echo "==> Numeric edge case 2: all pairwise scores tied at 2**55 (cap=1)"
echo "    Loss must be log(2) = 0.6931471805599453 and both gradients exactly 0."
jq '. + {score_cap: 1, learning_rate: 0}' "$TIED" \
  | curl -sS -X POST "$BASE_URL/v1/train/step" -H 'Content-Type: application/json' --data @- \
  | jq '{loss, loss_image_to_text, loss_text_to_image, tile_count,
         img_grad_max_abs: ([.image_tower.weight_grad[][] | if . < 0 then -. else . end] | max),
         txt_grad_max_abs: ([.text_tower.weight_grad[][] | if . < 0 then -. else . end] | max)}'

echo; echo "==> Update overflow: finite batch but lr*grad overflows float64"
echo "    Expect HTTP 422 NON_FINITE_COMPUTATION; weights and step counter unchanged."
OVF_RESP="$(mktemp)"
OVF_CODE="$(curl -sS -o "$OVF_RESP" -w '%{http_code}' -X POST "$BASE_URL/v1/train/step" \
  -H 'Content-Type: application/json' --data @"$OVERFLOW")"
echo "HTTP_STATUS=$OVF_CODE"
jq '{error: .error}' "$OVF_RESP"
rm -f "$OVF_RESP"
curl -sS "$BASE_URL/v1/state" | jq '{ok, step_count}'

echo; echo "Done. Strict numeric assertions (<=1e-6) and rollback checks:"
echo "    BASE_URL=$BASE_URL python scripts/live_check.py"
echo "    BASE_URL=$BASE_URL python scripts/edge_align_check.py"
