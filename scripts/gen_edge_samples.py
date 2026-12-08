#!/usr/bin/env python3
"""Generate the two numeric edge-case sample payloads under ``samples/``.

Both batches use two artifacts (``ART-A`` / ``ART-B``) with two photos and two
descriptions each (M=N=4, 8 same-number positive pairs out of 16 scores) and
feature widths matching the service defaults (image 6, text 5, embedding 4).
The features are solved against the service's *fixed* projection matrices so
that the projected dot-product scores realise exact target patterns:

1. ``edge_gap800_request.json`` -- every negative score is exactly 800 points
   higher than every positive score (positives at 0, negatives at 800).
   A naive ``exp(s - lse_tile)`` backward overflows here and produced NaN
   gradients on the old kernel; the stable kernel must return finite results
   with loss == 800 on both directions.

2. ``edge_tied_2p55_request.json`` -- all 16 pairwise scores are tied at
   ``2**55 = 36028797018963968``.  Float64 cannot represent ``log(2)`` on top
   of a number that large, so subtracting two reconstructed log-sum-exps
   cancelled the loss to 0; the stable formulation must return
   ``loss == log(2)`` with exactly zero tower-input gradients.

3. ``edge_update_overflow_request.json`` -- a benign finite batch whose SGD
   update ``W - learning_rate * grad`` overflows float64 (huge learning
   rate).  The API must answer HTTP 422 ``NON_FINITE_COMPUTATION`` and leave
   both tower weights and the step counter at their previous values.

Run inside an environment that can import the app + torch (the container has
both); the generated JSON files themselves are plain stdlib-readable data:

    PYTHONPATH=. python scripts/gen_edge_samples.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.tower import DualTower  # noqa: E402

SAMPLES = ROOT / "samples"
TWO_55 = 2.0 ** 55
GAP = 800.0
IMAGE_IDS = ["ART-A", "ART-A", "ART-B", "ART-B"]
TEXT_IDS = ["ART-A", "ART-A", "ART-B", "ART-B"]


def _solve_features(targets: torch.Tensor, weight: torch.Tensor) -> list[list[float]]:
    """Least-norm features X satisfying ``X @ weight.T == targets``.

    ``weight`` is an ``nn.Linear.weight`` of shape ``(out_dim, in_dim)``; the
    minimum-norm right inverse of its transpose maps a desired projection back
    to a feature vector of the service's input width.
    """
    pinv = torch.linalg.pinv(weight.t())  # (in_dim, out_dim)
    features = targets @ pinv
    assert torch.isfinite(features).all(), "edge features must stay finite"
    recon = features @ weight.t()
    err = (recon - targets).abs().max().item()
    assert err < 1e-8, f"feature reconstruction error too large: {err}"
    return features.tolist()


def _solve_exact_axis(scale: float, axis: int, weight: torch.Tensor) -> list[float]:
    """One feature row whose projection is *exactly* ``scale * e_axis``.

    A scaled minimum-norm solution accumulates absolute round-off of order
    ``scale * 1e-16``, which would destroy exact score tying at ``2**55``.
    Routing the scale through a vector in the kernel's nullspace instead keeps
    every off-axis component at the machine-zero level (~1e-17 regardless of
    scale), so all pairwise dot products come out bit-identical.
    """
    out_dim, in_dim = weight.shape
    one_hot = torch.nn.functional.one_hot(
        torch.tensor(axis), out_dim
    ).to(torch.float64)
    unit = _solve_features(one_hot.unsqueeze(0), weight)[0]
    v = torch.tensor(unit, dtype=torch.float64)
    # Vh rows [out_dim:] span the input-space nullspace of the projection.
    null_vectors = torch.linalg.svd(weight, full_matrices=True).Vh[out_dim:]
    if null_vectors.numel() == 0:
        v_null = torch.zeros_like(v)
    else:
        if null_vectors.dim() == 1:
            null_vectors = null_vectors.unsqueeze(0)
        null_basis = null_vectors.t()  # (in_dim, null_dim)
        coeffs = null_basis.t() @ v
        v_null = null_basis @ coeffs
    v_core = v - v_null  # the component carrying the unit-axis projection
    feature = scale * v_core + v_null
    assert torch.isfinite(feature).all()
    recon = feature @ weight.t()
    expected = torch.zeros(out_dim, dtype=torch.float64)
    expected[axis] = scale
    assert (recon - expected).abs().max().item() <= 1e-12 * max(1.0, abs(scale))
    return feature.tolist()


def main() -> None:
    tower = DualTower(
        settings.image_feature_dim,
        settings.text_feature_dim,
        settings.embed_dim,
        settings.fixed_init_seed,
        settings.init_scale,
    )
    w_img, w_txt = tower.initial_weights()

    # ---- (1) 800-point gap ------------------------------------------------
    # Projected image embeddings: A rows -> e1, B rows -> e2.
    p_gap = torch.tensor(
        [[0, 1, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
        dtype=torch.float64,
    )
    # Text columns 0,1 are ART-A and must score 0 against A images (e1) but
    # 800 against B images (e2): they project to GAP*e2.  Columns 2,3 are
    # ART-B and project to GAP*e1 (positive for A at 0, negative for B at 800).
    # Resulting score layout: positives on the diagonal blocks at 0, every
    # negative pair exactly GAP higher at 800.
    q_gap = torch.tensor(
        [[GAP, 0, 0, 0], [GAP, 0, 0, 0], [0, GAP, 0, 0], [0, GAP, 0, 0]],
        dtype=torch.float64,
    )
    gap_payload = {
        "_comment": (
            "Edge case: every negative pairwise score is 800 points higher "
            "than the positives (positives=0, negatives=800). Both directional "
            "losses must be 800 with finite gradients at any score_cap."
        ),
        "image_features": _solve_features(p_gap, w_img),
        "image_ids": IMAGE_IDS,
        "text_features": _solve_features(q_gap, w_txt),
        "text_ids": TEXT_IDS,
        "score_cap": 1,
        "learning_rate": 0.0,
    }

    # ---- (2) all scores tied at 2**55 ------------------------------------
    # Every image uses the SAME feature row projecting to e1 and every text
    # the same feature row projecting to 2**55*e1, so all 16 dot products are
    # bit-identical (the off-axis parts are machine zero via the nullspace).
    # With perfectly tied scores the analytic tower-input gradients are zero.
    tied_image_row = _solve_exact_axis(1.0, 0, w_img)
    tied_text_row = _solve_exact_axis(TWO_55, 0, w_txt)
    tied_payload = {
        "_comment": (
            "Edge case: all 16 pairwise scores are tied at 2**55 = "
            f"{int(TWO_55)}. The merged loss must be log(2) with zero "
            "tower-input gradients at any score_cap; the old kernel returned "
            "loss 0 with bogus ~2**54 gradients."
        ),
        "image_features": [tied_image_row for _ in range(4)],
        "image_ids": IMAGE_IDS,
        "text_features": [tied_text_row for _ in range(4)],
        "text_ids": TEXT_IDS,
        "score_cap": 1,
        "learning_rate": 0.0,
    }

    # ---- (3) update overflow ---------------------------------------------
    # All features and the forward pass stay finite and ordinary, but the
    # feature scale (~100) makes the tower weight gradients O(10); multiplied
    # by the finite learning rate 1e308 the SGD candidate W - lr*grad reaches
    # ~1e309, beyond the float64 maximum (~1.8e308).  The step must be rejected
    # with 422 before the live weights are touched.
    big = 100.0
    row_img_a = [0.37, -0.21, 0.88, 0.05, -0.64, 0.12]
    row_img_b = [-0.74, 0.52, 0.19, -0.91, 0.33, 0.46]
    row_txt_a = [0.15, -0.83, 0.42, 0.67, -0.29]
    row_txt_b = [0.91, 0.08, -0.55, 0.24, 0.71]
    overflow_payload = {
        "_comment": (
            "Update-overflow case: finite features/scores/gradients, but the "
            "SGD candidate W - learning_rate*grad overflows float64 (gradient "
            "~O(10) times learning_rate 1e308). The API must return 422 "
            "NON_FINITE_COMPUTATION and keep both tower weights and the step "
            "counter unchanged."
        ),
        "image_features": [
            [big * v for v in row_img_a],
            [big * v for v in row_img_a],
            [big * v for v in row_img_b],
            [big * v for v in row_img_b],
        ],
        "image_ids": IMAGE_IDS,
        "text_features": [
            [big * v for v in row_txt_a],
            [big * v for v in row_txt_a],
            [big * v for v in row_txt_b],
            [big * v for v in row_txt_b],
        ],
        "text_ids": TEXT_IDS,
        "score_cap": 1,
        "learning_rate": 1e308,
    }

    SAMPLES.mkdir(parents=True, exist_ok=True)
    for name, payload in (
        ("edge_gap800_request.json", gap_payload),
        ("edge_tied_2p55_request.json", tied_payload),
        ("edge_update_overflow_request.json", overflow_payload),
    ):
        (SAMPLES / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"wrote {SAMPLES / name}")

    # Self-check: print the realised score matrices and assert the patterns.
    def score_matrix(payload: dict) -> torch.Tensor:
        with torch.no_grad():
            p = torch.tensor(payload["image_features"], dtype=torch.float64) @ w_img.t()
            q = torch.tensor(payload["text_features"], dtype=torch.float64) @ w_txt.t()
            return p @ q.t()

    s_gap = score_matrix(gap_payload)
    mask = torch.tensor(
        [[TEXT_IDS[j] == IMAGE_IDS[i] for j in range(4)] for i in range(4)],
        dtype=torch.bool,
    )
    pos_vals = s_gap[mask]
    neg_vals = s_gap[~mask]
    print("\nrealised gap-800 score matrix:\n", s_gap)
    print(f"positive scores: max|s|={pos_vals.abs().max():.3e} (target 0); "
          f"negative scores: min={neg_vals.min():.6f} max={neg_vals.max():.6f} (target 800)")
    assert pos_vals.abs().max() < 1e-9
    assert (neg_vals - GAP).abs().max() < 1e-9

    s_tied = score_matrix(tied_payload)
    print("realised tied score matrix:\n", s_tied)
    print("all 16 scores bit-identical:", bool((s_tied == s_tied[0, 0]).all()))
    assert bool((s_tied == s_tied[0, 0]).all())
    print("target 2**55 =", TWO_55, " realised =", float(s_tied[0, 0]))


if __name__ == "__main__":
    main()
