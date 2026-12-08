"""Tests for the bounded chunked bidirectional loss kernel.

The chunked custom autograd op is compared against an independent full-matrix
reference across many shapes, caps (including cap=1) and random seeds.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from app.chunked_loss import (
    ChunkedBidirLoss,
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
