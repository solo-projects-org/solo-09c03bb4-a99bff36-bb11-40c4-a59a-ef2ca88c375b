#!/usr/bin/env python3
"""Generate deterministic API sample payloads under ``samples/``.

The main sample has 3 artifacts with several photos / descriptions each:

    ART-A: 2 images x 3 texts   (6 positive pairs)
    ART-B: 2 images x 2 texts   (4 positive pairs)
    ART-C: 2 images x 3 texts   (6 positive pairs)

M = 6 images, N = 8 texts -> 48 pairwise scores.  The sample sets
``score_cap = 2`` (< row width 8), so every row is split into 1x2 tiles and
every artifact's positive pairs land in *different* tiles (cross-block
positives).  ``scripts/live_check.py`` and ``scripts/align_check.py`` also
exercise cap = 1 and other values.

Run with any Python 3 (stdlib only):  python3 scripts/gen_samples.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

IMAGE_DIM = 6
TEXT_DIM = 5
SCORE_CAP = 2


def feature_vec(key: int, dim: int) -> list[float]:
    """Deterministic smooth pseudo-feature in roughly [-1.6, 1.6]."""
    out = []
    for k in range(dim):
        v = (
            math.sin((key + 1) * 1.37 + (k + 1) * 0.91)
            + 0.6 * math.cos((key + 1) * 0.53 - (k + 1) * 0.37)
        )
        out.append(round(v, 6))
    return out


def build_cross_block() -> dict:
    image_ids = ["ART-A", "ART-A", "ART-B", "ART-B", "ART-C", "ART-C"]
    text_ids = [
        "ART-A", "ART-A", "ART-A",
        "ART-B", "ART-B",
        "ART-C", "ART-C", "ART-C",
    ]
    image_features = [feature_vec(k, IMAGE_DIM) for k in range(len(image_ids))]
    text_features = [feature_vec(10 + k, TEXT_DIM) for k in range(len(text_ids))]
    return {
        "_comment": (
            "Cross-block positive sample: 6 photos / 8 descriptions over 3 "
            "artifacts (16 same-number positive pairs among 48 scores). "
            "score_cap=2 tiles the 6x8 score matrix into 1x2 blocks; each "
            "artifact's positives span multiple blocks."
        ),
        "image_features": image_features,
        "image_ids": image_ids,
        "text_features": text_features,
        "text_ids": text_ids,
        "score_cap": SCORE_CAP,
    }


def build_missing_positive(base: dict) -> dict:
    """A batch where one image and one text have no same-number counterpart."""
    payload = {k: v for k, v in base.items() if not k.startswith("_")}
    payload = json.loads(json.dumps(payload))  # deep copy
    payload["score_cap"] = 2
    payload["image_ids"][0] = "ART-ORPHAN-IMAGE"   # no text carries this id
    payload["text_ids"][-1] = "ART-ORPHAN-TEXT"    # no image carries this id
    payload["_comment"] = (
        "Rollback sample: image row 0 and text row 7 reference artifact "
        "numbers absent from the other side. The API must reject the whole "
        "step with MISSING_POSITIVE and leave the weights unchanged."
    )
    return payload


def main() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    cross = build_cross_block()
    missing = build_missing_positive(cross)

    (SAMPLES / "cross_block_request.json").write_text(
        json.dumps(cross, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (SAMPLES / "missing_positive_request.json").write_text(
        json.dumps(missing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Quick structural summary.
    pos = 0
    for iid in cross["image_ids"]:
        pos += sum(1 for tid in cross["text_ids"] if tid == iid)
    print(f"wrote {SAMPLES/'cross_block_request.json'}")
    print(f"  images={len(cross['image_ids'])} texts={len(cross['text_ids'])} "
          f"pairs={len(cross['image_ids'])*len(cross['text_ids'])} "
          f"positive_pairs={pos} cap={cross['score_cap']}")
    print(f"wrote {SAMPLES/'missing_positive_request.json'}")


if __name__ == "__main__":
    main()
