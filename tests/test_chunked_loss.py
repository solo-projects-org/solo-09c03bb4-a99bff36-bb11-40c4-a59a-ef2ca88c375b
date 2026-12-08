"""Tests for the bounded chunked bidirectional loss kernel.

The chunked custom autograd op is compared against an independent full-matrix
reference across many shapes, caps (including cap=1) and random seeds.  It
also covers the numerical edge cases that broke the naive formulation:
800-point positive/negative gaps and all-tied scores at 2**55.
"""

from __future__ import annotations

import math

import pytest
import torch

from app.chunked_loss import (
    ChunkedBidirLoss,
    NonFiniteComputationError,
    build_positive_index_lists,
    iter_tiles,
)

torch.manual_seed(20241208)


def _ids(m: int, n: int, n_artifacts: int = 3):
    """Artifact ids with every label guaranteed to appear on both sides."""
    k = max(1, min(n_artifacts, m, n))
    labels = [f"A{a}" for a in range(k)]
    image_ids = [labels[i % k] for i in range(m)]
    text_ids = [labels[j % k] for j in range(n)]
    return image_ids, text_ids


def _full_reference(P: torch.Tensor, Q: torch.Tensor, pos_txt, pos_img, m, n):
    P2 = P.detach().clone().requires_grad_(True)
    Q2 = Q.detach().clone().requires_grad_(True)
    S = P2 @ Q2.t()

    mask_i2t = torch.zeros((m, n), dtype=torch.bool)
    for i, js in enumerate(pos_txt):
        for j in js:
            mask_i2t[i, j] = True
    # The same M x N pair mask serves both directions: column j's positives
    # are exactly the True entries in mask[:, j].
    mask_t2i = mask_i2t

    l_i2t = (
        torch.logsumexp(S, dim=1)
        - torch.logsumexp(S.masked_fill(~mask_i2t, float("-inf")), dim=1)
    ).mean()
    l_t2i = (
        torch.logsumexp(S, dim=0)
        - torch.logsumexp(S.masked_fill(~mask_t2i, float("-inf")), dim=0)
    ).mean()
    loss = 0.5 * (l_i2t + l_t2i)
    loss.backward()
    return float(loss.item()), P2.grad.detach(), Q2.grad.detach()


@pytest.mark.parametrize("m,n,d", [(1, 1, 2), (2, 3, 4), (6, 8, 4), (10, 12, 5), (7, 5, 3)])
@pytest.mark.parametrize("cap", [1, 2, 3, 5, 8, 13, 1000])
def test_chunked_matches_full_batch(m, n, d, cap):
    image_ids, text_ids = _ids(m, n)
    pos_txt, pos_img, missing = build_positive_index_lists(image_ids, text_ids)
    assert not missing, missing

    P = torch.randn(m, d, dtype=torch.float64) * 0.3
    Q = torch.randn(n, d, dtype=torch.float64) * 0.3
    P.requires_grad_(True)
    Q.requires_grad_(True)

    loss_out, li, lt = ChunkedBidirLoss.apply(P, Q, pos_txt, pos_img, m, n, cap)
    loss_out.backward()

    ref_loss, ref_gp, ref_gq = _full_reference(P, Q, pos_txt, pos_img, m, n)

    d_loss = abs(float(loss_out.item()) - ref_loss)
    assert d_loss <= 1e-6, (m, n, d, cap, d_loss)
    assert (P.grad - ref_gp).abs().max().item() <= 1e-6
    assert (Q.grad - ref_gq).abs().max().item() <= 1e-6
    # Tighter numerical agreement for float64.
    assert d_loss < 1e-10
    assert (P.grad - ref_gp).abs().max().item() < 1e-10
    assert (Q.grad - ref_gq).abs().max().item() < 1e-10


def test_cap_one_on_larger_batch():
    m, n, d, cap = 12, 10, 6, 1
    image_ids, text_ids = _ids(m, n, n_artifacts=4)
    pos_txt, pos_img, missing = build_positive_index_lists(image_ids, text_ids)
    assert not missing
    P = torch.randn(m, d, dtype=torch.float64)
    Q = torch.randn(n, d, dtype=torch.float64)
    P.requires_grad_(True)
    Q.requires_grad_(True)
    loss_out, _, _ = ChunkedBidirLoss.apply(P, Q, pos_txt, pos_img, m, n, cap)
    loss_out.backward()
    ref_loss, ref_gp, ref_gq = _full_reference(P, Q, pos_txt, pos_img, m, n)
    assert abs(float(loss_out) - ref_loss) <= 1e-6
    assert (P.grad - ref_gp).abs().max() <= 1e-6
    assert (Q.grad - ref_gq).abs().max() <= 1e-6


@pytest.mark.parametrize("m,n,cap", [(6, 8, 2), (5, 5, 1), (4, 7, 3), (3, 3, 9), (10, 4, 2)])
def test_tiles_are_bounded_and_partition_matrix(m, n, cap):
    coverage = torch.zeros((m, n), dtype=torch.int64)
    tiles = list(iter_tiles(m, n, cap))
    assert tiles, "at least one tile expected"
    for r0, r1, c0, c1 in tiles:
        assert 0 <= r0 < r1 <= m
        assert 0 <= c0 < c1 <= n
        assert (r1 - r0) * (c1 - c0) <= cap, "tile exceeds score cap"
        coverage[r0:r1, c0:c1] += 1
    assert (coverage == 1).all(), "tiles must partition every pair exactly once"


def test_invalid_cap_rejected():
    with pytest.raises(ValueError):
        list(iter_tiles(4, 4, 0))


def test_missing_positive_detection():
    pos_txt, pos_img, missing = build_positive_index_lists(
        image_ids=["A", "B"],
        text_ids=["A", "C"],
    )
    # image B has no text B; text C has no image C.
    assert pos_txt[1] == []
    assert pos_img[1] == []
    codes = {(d["side"], d["artifact_id"]) for d in missing}
    assert ("image", "B") in codes
    assert ("text", "C") in codes


def test_multi_photo_multi_description_all_positives():
    pos_txt, pos_img, missing = build_positive_index_lists(
        image_ids=["X", "X", "Y"],
        text_ids=["X", "X", "X", "Y"],
    )
    assert not missing
    # Both X images pair with all three X texts -> 6 positives per... total 7.
    assert sorted(pos_txt[0]) == [0, 1, 2]
    assert sorted(pos_txt[1]) == [0, 1, 2]
    assert sorted(pos_txt[2]) == [3]
    assert sorted(pos_img[0]) == [0, 1]
    assert sorted(pos_img[1]) == [0, 1]
    assert sorted(pos_img[2]) == [0, 1]  # three X texts all see both X images
    assert sorted(pos_img[3]) == [2]     # the Y text sees image Y


# --------------------------------------------------------------------------- #
# Numerical edge cases (the regressions fixed in the stable max-shift kernel)
# --------------------------------------------------------------------------- #
def _edge_inputs(kind: str):
    """4x4 two-artifact tensors realising the two pathological score layouts."""
    m = n = 4
    d = 3
    ids = ["A", "A", "B", "B"]
    P = torch.zeros(m, d, dtype=torch.float64)
    Q = torch.zeros(n, d, dtype=torch.float64)
    if kind == "tied":
        # Every score exactly 2**55: identical P rows (e1), identical Q rows.
        P[:, 0] = 1.0
        Q[:, 0] = 2.0 ** 55
    elif kind == "gap":
        # Positives at 0 on the diagonal blocks, every negative exactly +800.
        P[0:2, 0] = 1.0
        P[2:4, 1] = 1.0
        Q[0:2, 0] = 0.0
        Q[0:2, 1] = 800.0
        Q[2:4, 0] = 800.0
        Q[2:4, 1] = 0.0
    else:
        raise AssertionError(kind)
    return P, Q, ids


@pytest.mark.parametrize("cap", [1, 2, 3, 16])
def test_tied_huge_scores_loss_is_log2_with_zero_grad(cap):
    P, Q, ids = _edge_inputs("tied")
    pos_txt, pos_img, missing = build_positive_index_lists(ids, ids)
    assert not missing
    P = P.clone().requires_grad_(True)
    Q = Q.clone().requires_grad_(True)
    loss, li, lt = ChunkedBidirLoss.apply(P, Q, pos_txt, pos_img, 4, 4, cap)
    loss.backward()
    expected = math.log(2.0)
    # The old kernel returned 0.0 here (LSE cancellation) with ~2**54 grads.
    assert abs(float(loss) - expected) < 1e-12
    assert abs(float(li) - expected) < 1e-12
    assert abs(float(lt) - expected) < 1e-12
    assert P.grad.abs().max().item() == 0.0
    assert Q.grad.abs().max().item() == 0.0


@pytest.mark.parametrize("cap", [1, 2, 3, 16])
def test_800_point_gap_stays_finite_and_cap_invariant(cap):
    P, Q, ids = _edge_inputs("gap")
    pos_txt, pos_img, missing = build_positive_index_lists(ids, ids)
    assert not missing
    P = P.clone().requires_grad_(True)
    Q = Q.clone().requires_grad_(True)
    loss, li, lt = ChunkedBidirLoss.apply(P, Q, pos_txt, pos_img, 4, 4, cap)
    loss.backward()
    # The old kernel produced NaN gradients (and NaN loss on full tiles).
    assert torch.isfinite(loss) and torch.isfinite(li) and torch.isfinite(lt)
    assert torch.isfinite(P.grad).all() and torch.isfinite(Q.grad).all()
    assert abs(float(loss) - 800.0) < 1e-9
    assert abs(float(li) - 800.0) < 1e-9
    assert abs(float(lt) - 800.0) < 1e-9


def test_stable_kernel_matches_a_stable_full_matrix_on_edge_layouts():
    """Cross-check the chunked kernel against an independent max-shift reference."""

    def reference(P, Q, mask):
        m, n = P.shape
        row_max = S.max(dim=1, keepdim=True).values
        col_max = S.max(dim=0, keepdim=True).values
        full_r = torch.exp(S - row_max).sum(1)
        full_c = torch.exp(S - col_max).sum(0)
        masked = torch.where(mask, S, torch.full_like(S, float("-inf")))
        pr_max = masked.max(1, keepdim=True).values
        pc_max = masked.max(0, keepdim=True).values
        pr_safe = torch.where(torch.isfinite(pr_max), pr_max, torch.zeros_like(pr_max))
        pc_safe = torch.where(torch.isfinite(pc_max), pc_max, torch.zeros_like(pc_max))
        pos_r = torch.where(mask, torch.exp(S - pr_safe), torch.zeros_like(S)).sum(1)
        pos_c = torch.where(mask, torch.exp(S - pc_safe), torch.zeros_like(S)).sum(0)
        li = (torch.log(full_r) - torch.log(pos_r)
              + (row_max - pr_max).squeeze(1)).mean()
        lt = (torch.log(full_c) - torch.log(pos_c)
              + (col_max - pc_max).squeeze(0)).mean()
        return 0.5 * (li + lt)

    for kind in ("tied", "gap"):
        P0, Q0, ids = _edge_inputs(kind)
        pos_txt, pos_img, _ = build_positive_index_lists(ids, ids)
        mask = torch.zeros((4, 4), dtype=torch.bool)
        for i, js in enumerate(pos_txt):
            for j in js:
                mask[i, j] = True
        for cap in (1, 2, 16):
            P = P0.clone().requires_grad_(True)
            Q = Q0.clone().requires_grad_(True)
            loss, _, _ = ChunkedBidirLoss.apply(P, Q, pos_txt, pos_img, 4, 4, cap)
            loss.backward()
            with torch.no_grad():
                S = P0 @ Q0.t()
                ref = reference(P0, Q0, mask)
            assert abs(float(loss) - float(ref)) <= 1e-6, (kind, cap)


def test_non_finite_score_is_rejected_not_poisoned():
    # Dot product itself overflows float64 -> the forward guard must raise
    # NonFiniteComputationError rather than returning NaN/inf silently.
    ids = ["A", "A", "B", "B"]
    pos_txt, pos_img, _ = build_positive_index_lists(ids, ids)
    P = torch.ones(4, 2, dtype=torch.float64)
    Q = torch.full((4, 2), 1e308, dtype=torch.float64)
    P.requires_grad_(True)
    Q.requires_grad_(True)
    with pytest.raises(NonFiniteComputationError):
        loss, _, _ = ChunkedBidirLoss.apply(P, Q, pos_txt, pos_img, 4, 4, 1)
        loss.backward()
