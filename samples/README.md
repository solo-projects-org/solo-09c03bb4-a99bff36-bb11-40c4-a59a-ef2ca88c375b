# API samples

These payloads are generated deterministically by
[`scripts/gen_samples.py`](../scripts/gen_samples.py) (stdlib only):

```bash
python3 scripts/gen_samples.py   # regenerate the two JSON files
```

## `cross_block_request.json` — positives cross chunk blocks

A small but multi-photo / multi-description batch for three artifacts:

| artifact | images (rows) | texts (cols) | same-number positive pairs |
|----------|---------------|--------------|----------------------------|
| `ART-A`  | 2             | 3            | 2 × 3 = 6                  |
| `ART-B`  | 2             | 2            | 2 × 2 = 4                  |
| `ART-C`  | 2             | 3            | 2 × 3 = 6                  |

So the batch is **M = 6 images × N = 8 texts = 48 pairwise scores**, with
**16 positive pairs**. The request sets `"score_cap": 2`, which is *smaller
than one row* (8). The kernel tiles the matrix into `1 × 2` blocks
(24 tiles, each holding exactly 2 scores); for every artifact its positive
pairs land in several different tiles — i.e. **正例跨块**.

Feature widths match the service defaults: image vectors length 6
(`IMAGE_FEATURE_DIM=6`), text vectors length 5 (`TEXT_FEATURE_DIM=5`),
projection output width 4 (`EMBED_DIM=4`).

## `missing_positive_request.json` — whole-step rollback

Derived from the cross-block sample but with image row 0 renumbered to
`ART-ORPHAN-IMAGE` and text row 7 renumbered to `ART-ORPHAN-TEXT`. Neither
number appears on the opposite side, so the endpoint returns
`422 MISSING_POSITIVE` with a `details` list and leaves both towers at their
current weights (the next valid call uses the same weights).

## Try it against Docker Compose

```bash
docker compose up --build          # serves http://localhost:8000
bash samples/curl_demo.sh          # curl + jq walkthrough
BASE_URL=http://localhost:8000 python scripts/live_check.py
```

Or against a local uvicorn:

```bash
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 &
bash samples/curl_demo.sh http://127.0.0.1:8000
```

The curl demo prints the loss, both directional means, tile count and
gradient magnitudes for `score_cap = 2` and `score_cap = 1`, then shows the
422 rollback response and the unchanged `step_count`.
