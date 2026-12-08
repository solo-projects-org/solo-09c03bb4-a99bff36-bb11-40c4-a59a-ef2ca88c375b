"""Memory-bounded chunked bidirectional softmax loss.

The pairwise score matrix is ``S = P @ Q.T`` with shape ``(M, N)`` where
``P`` are projected image features ``(M, D)`` and ``Q`` projected text
features ``(N, D)``.

A request supplies ``score_cap``: the maximum number of pairwise scores that
may be *simultaneously* materialised.  The matrix is partitioned into
contiguous rectangular tiles whose element count is always ``<= score_cap``.
The same tiling is replayed in the custom autograd backward (tile scores are
recomputed), so neither forward nor backward ever allocates the full
``M x N`` matrix -- and not even one full row when ``score_cap < N``.

Loss definition (all arithmetic float64 on CPU)::

    PosT(i) = {j : text_id[j] == image_id[i]}      (all same-number texts)
    PosI(j) = {i : image_id[i] == text_id[j]}      (all same-number images)

    L_i2t = mean_i [ log sum_j exp(s_ij)
                     - log sum_{j in PosT(i)} exp(s_ij) ]
    L_t2i = mean_j [ log sum_i exp(s_ij)
                     - log sum_{i in PosI(j)} exp(s_ij) ]
    L     = 0.5 * (L_i2t + L_t2i)

i.e. each direction applies a full-candidate softmax, takes the negative log
of the *sum of positive probabilities* per row/column, averages per side and
merges the two means with equal weight.

The backward implements the exact analytic gradient::

    dL/ds_ij = 0.5 * ( 1/M * (softmax_row(s_i)_j - qT_ij)
                     + 1/N * (softmax_col(s_j)_i - qI_ij) )

where ``qT_ij = 1[j in PosT(i)] exp(s_ij) / sum_{k in PosT(i)} exp(s_ik)``
and symmetrically for columns.  Gradients wrt ``P`` and ``Q`` are accumulated
tile by tile with small matmuls, so the pairwise-gradient matrix is never
materialised either.
"""

from __future__ import annotations

from typing import Iterator, Sequence

import torch

NEG_INF = float("-inf")


# --------------------------------------------------------------------------- #
# Tiling
# --------------------------------------------------------------------------- #
def iter_tiles(m: int, n: int, cap: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield half-open tiles ``(r0, r1, c0, c1)`` covering an ``M x N`` matrix.

    Every tile satisfies ``(r1 - r0) * (c1 - c0) <= cap`` and the tiles form a
    disjoint partition of all ``M * N`` pairs.

    When ``cap >= N`` a tile spans all columns of a block of rows
    (``r_block * N <= cap``).  When ``cap < N`` even one row does not fit, so
    each row is split into width-``cap`` segments.
    """
    if not isinstance(cap, int) or cap < 1:
        raise ValueError("score_cap must be a positive integer (>= 1)")
    if m < 1 or n < 1:
        raise ValueError("batch dimensions must be positive")

    if cap >= n:
        row_block = max(1, cap // n)
        for r0 in range(0, m, row_block):
            r1 = min(m, r0 + row_block)
            yield r0, r1, 0, n
    else:
        for r0 in range(m):
            for c0 in range(0, n, cap):
                c1 = min(n, c0 + cap)
                yield r0, r0 + 1, c0, c1


def tile_count(m: int, n: int, cap: int) -> int:
    return sum(1 for _ in iter_tiles(m, n, cap))


# --------------------------------------------------------------------------- #
# Positive-index construction / validation
# --------------------------------------------------------------------------- #
def build_positive_index_lists(
    image_ids: Sequence[str], text_ids: Sequence[str]
) -> tuple[list[list[int]], list[list[int]], list[dict]]:
    """Build the cartesian same-artifact positive index sets.

    Returns ``(pos_text_for_image, pos_image_for_text, missing)`` where
    ``missing`` lists every sample that has no positive counterpart.  The
    caller must reject the whole step when ``missing`` is non-empty.
    """
    text_by_id: dict[str, list[int]] = {}
    for j, tid in enumerate(text_ids):
        text_by_id.setdefault(str(tid), []).append(j)

    image_by_id: dict[str, list[int]] = {}
    for i, iid in enumerate(image_ids):
        image_by_id.setdefault(str(iid), []).append(i)

    pos_text_for_image = [text_by_id.get(str(iid), []) for iid in image_ids]
    pos_image_for_text = [image_by_id.get(str(tid), []) for tid in text_ids]

    missing: list[dict] = []
    for i, iid in enumerate(image_ids):
        if not pos_text_for_image[i]:
            missing.append(
                {"side": "image", "index": i, "artifact_id": str(iid),
                 "reason": "no text with the same artifact number"}
            )
    for j, tid in enumerate(text_ids):
        if not pos_image_for_text[j]:
            missing.append(
                {"side": "text", "index": j, "artifact_id": str(tid),
                 "reason": "no image with the same artifact number"}
            )
    return pos_text_for_image, pos_image_for_text, missing


# --------------------------------------------------------------------------- #
# Tile masks and stable online log-sum-exp accumulation
# --------------------------------------------------------------------------- #
def _row_positive_mask(
    r0: int, r1: int, c0: int, c1: int, pos_cols_by_row: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Bool mask of shape ``(r1-r0, c1-c0)`` for row-side positives in a tile."""
    r, c = r1 - r0, c1 - c0
    mask = torch.zeros((r, c), dtype=torch.bool)
    for lr, gi in enumerate(range(r0, r1)):
        for gj in pos_cols_by_row[gi]:
            if c0 <= gj < c1:
                mask[lr, gj - c0] = True
    return mask


def _col_positive_mask(
    r0: int, r1: int, c0: int, c1: int, pos_rows_by_col: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Bool mask of shape ``(r1-r0, c1-c0)`` for column-side positives in a tile."""
    r, c = r1 - r0, c1 - c0
    mask = torch.zeros((r, c), dtype=torch.bool)
    for lc, gj in enumerate(range(c0, c1)):
        for gi in pos_rows_by_col[gj]:
            if r0 <= gi < r1:
                mask[gi - r0, lc] = True
    return mask


def _merge_online(
    max_acc: torch.Tensor,
    sum_acc: torch.Tensor,
    idx: torch.Tensor,
    tile_max: torch.Tensor,
    tile_sum_rel: torch.Tensor,
) -> None:
    """Merge per-line tile statistics into running stable LSE accumulators.

    ``max_acc[k]`` / ``sum_acc[k]`` describe ``sum exp(x - max_acc)`` over all
    tiles seen so far for global line ``idx[k]``.  ``tile_max`` is the per-line
    max inside this tile (``-inf`` for lines with no relevant entry) and
    ``tile_sum_rel`` is ``sum exp(x - tile_max)`` (0 for empty lines).
    Inactive (empty) lines are left untouched.
    """
    active = torch.isfinite(tile_max)
    if not bool(active.any()):
        return
    sel = active.nonzero(as_tuple=False).flatten()
    ai = idx[sel]
    tm = tile_max[sel]
    ts = tile_sum_rel[sel]

    old_max = max_acc[ai]
    old_sum = sum_acc[ai]
    new_max = torch.maximum(old_max, tm)
    sum_acc[ai] = (
        old_sum * torch.exp(old_max - new_max)
        + ts * torch.exp(tm - new_max)
    )
    max_acc[ai] = new_max


def _tile_positive_stats(
    T: torch.Tensor, mask: torch.Tensor, dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-line positive max and relative sum for one tile.

    Returns ``(tile_max, tile_sum_rel)``; lines with no positive entry get
    ``(-inf, 0)``.  No NaN is produced for empty lines.
    """
    masked = T.masked_fill(~mask, NEG_INF)
    tile_max = masked.max(dim=dim).values  # -inf where the whole line is masked
    safe_max = torch.where(
        torch.isfinite(tile_max), tile_max, torch.zeros_like(tile_max)
    )
    # Multiply by the mask so masked-out scores never contribute; safe_max is
    # finite everywhere, hence the subtraction below is always finite.
    rel = torch.exp(T - _unsqueeze_dim(safe_max, dim, T.dim())) * mask.to(T.dtype)
    tile_sum_rel = rel.sum(dim=dim)
    return tile_max, tile_sum_rel


def _unsqueeze_dim(v: torch.Tensor, dim: int, ndim: int) -> torch.Tensor:
    if ndim == 2:
        return v.unsqueeze(1) if dim == 1 else v.unsqueeze(0)
    raise RuntimeError(f"unsupported rank {ndim}")


# --------------------------------------------------------------------------- #
# Chunked statistics / loss (used by the custom Function forward)
# --------------------------------------------------------------------------- #
def chunked_statistics(
    P: torch.Tensor,
    Q: torch.Tensor,
    pos_cols_by_row: Sequence[Sequence[int]],
    pos_rows_by_col: Sequence[Sequence[int]],
    cap: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run the bounded tile pass and return the four per-line log-sum-exps.

    Returns ``(lse_row, lp_row, lse_col, lp_col, tile_count)`` where
    ``lse_row[i] = log sum_j s_ij``, ``lp_row[i] = log sum_{j in PosT(i)} s_ij``
    and the column analogues.
    """
    m = P.shape[0]
    n = Q.shape[0]
    dt = P.dtype
    device = P.device

    row_max = torch.full((m,), NEG_INF, dtype=dt, device=device)
    row_sum = torch.zeros((m,), dtype=dt, device=device)
    col_max = torch.full((n,), NEG_INF, dtype=dt, device=device)
    col_sum = torch.zeros((n,), dtype=dt, device=device)
    rp_max = torch.full((m,), NEG_INF, dtype=dt, device=device)
    rp_sum = torch.zeros((m,), dtype=dt, device=device)
    cp_max = torch.full((n,), NEG_INF, dtype=dt, device=device)
    cp_sum = torch.zeros((n,), dtype=dt, device=device)

    n_tiles = 0
    for r0, r1, c0, c1 in iter_tiles(m, n, cap):
        n_tiles += 1
        # The only pairwise-score tensor materialised for this block:
        # r*c <= cap elements.
        T = P[r0:r1] @ Q[c0:c1].t()
        rr = torch.arange(r0, r1, device=device)
        cc = torch.arange(c0, c1, device=device)

        # ---- full-candidate row LSE (image -> text) ----
        t_row_max = T.max(dim=1).values
        t_row_lse = torch.logsumexp(T, dim=1)
        old_row_max = row_max[rr]
        new_row_max = torch.maximum(old_row_max, t_row_max)
        row_sum[rr] = (
            row_sum[rr] * torch.exp(old_row_max - new_row_max)
            + torch.exp(t_row_lse - new_row_max)
        )
        row_max[rr] = new_row_max

        # ---- full-candidate column LSE (text -> image) ----
        t_col_max = T.max(dim=0).values
        t_col_lse = torch.logsumexp(T, dim=0)
        old_col_max = col_max[cc]
        new_col_max = torch.maximum(old_col_max, t_col_max)
        col_sum[cc] = (
            col_sum[cc] * torch.exp(old_col_max - new_col_max)
            + torch.exp(t_col_lse - new_col_max)
        )
        col_max[cc] = new_col_max

        # ---- positive-only row LSE ----
        mask_row = _row_positive_mask(r0, r1, c0, c1, pos_cols_by_row)
        pt_max, pt_sum = _tile_positive_stats(T, mask_row, dim=1)
        _merge_online(rp_max, rp_sum, rr, pt_max, pt_sum)

        # ---- positive-only column LSE ----
        mask_col = _col_positive_mask(r0, r1, c0, c1, pos_rows_by_col)
        pc_max, pc_sum = _tile_positive_stats(T, mask_col, dim=0)
        _merge_online(cp_max, cp_sum, cc, pc_max, pc_sum)

    lse_row = row_max + torch.log(row_sum)
    lp_row = rp_max + torch.log(rp_sum)
    lse_col = col_max + torch.log(col_sum)
    lp_col = cp_max + torch.log(cp_sum)
    return lse_row, lp_row, lse_col, lp_col, n_tiles


class ChunkedBidirLoss(torch.autograd.Function):
    """Custom autograd op implementing the chunked bidirectional loss.

    Forward computes the scalar loss (plus the two side means as auxiliary
    outputs) with the bounded tile pass.  Backward replays tiles, forms the
    exact score gradient tile-by-tile and accumulates ``grad_P`` / ``grad_Q``
    through small chunk matmuls.
    """

    @staticmethod
    def forward(
        ctx,
        P: torch.Tensor,
        Q: torch.Tensor,
        pos_cols_by_row: Sequence[Sequence[int]],
        pos_rows_by_col: Sequence[Sequence[int]],
        m: int,
        n: int,
        cap: int,
    ):
        ctx.pos_cols_by_row = pos_cols_by_row
        ctx.pos_rows_by_col = pos_rows_by_col
        ctx.m = m
        ctx.n = n
        ctx.cap = cap

        with torch.no_grad():
            lse_row, lp_row, lse_col, lp_col, n_tiles = chunked_statistics(
                P, Q, pos_cols_by_row, pos_rows_by_col, cap
            )
            loss_i2t = (lse_row - lp_row).mean()
            loss_t2i = (lse_col - lp_col).mean()
            loss = 0.5 * (loss_i2t + loss_t2i)

        ctx.n_tiles = n_tiles
        ctx.save_for_backward(P, Q, lse_row, lp_row, lse_col, lp_col)
        # Return the total first (this is what the caller differentiates);
        # the two side means are auxiliary values for reporting only.
        return loss.detach(), loss_i2t.detach(), loss_t2i.detach()

    @staticmethod
    def backward(ctx, grad_loss, grad_i2t=None, grad_t2i=None):
        P, Q, lse_row, lp_row, lse_col, lp_col = ctx.saved_tensors
        m, n, cap = ctx.m, ctx.n, ctx.cap
        pos_cols_by_row = ctx.pos_cols_by_row
        pos_rows_by_col = ctx.pos_rows_by_col

        if grad_loss is None:
            grad_loss = torch.ones((), dtype=P.dtype, device=P.device)

        grad_P = torch.zeros_like(P)
        grad_Q = torch.zeros_like(Q)
        inv_m = 1.0 / m
        inv_n = 1.0 / n
        half = 0.5

        with torch.no_grad():
            for r0, r1, c0, c1 in iter_tiles(m, n, cap):
                # Recompute this tile's scores instead of retaining the full
                # matrix: at most cap pairwise scores are live here.
                T = P[r0:r1] @ Q[c0:c1].t()
                rr = torch.arange(r0, r1, device=P.device)
                cc = torch.arange(c0, c1, device=P.device)

                # Full-candidate softmax probabilities restricted to tile.
                p_row = torch.exp(T - lse_row[rr].unsqueeze(1))
                p_col = torch.exp(T - lse_col[cc].unsqueeze(0))

                # Positive distributions restricted to tile.
                mask_row = _row_positive_mask(r0, r1, c0, c1, pos_cols_by_row)
                q_row = mask_row.to(T.dtype) * torch.exp(
                    T - lp_row[rr].unsqueeze(1)
                )
                mask_col = _col_positive_mask(r0, r1, c0, c1, pos_rows_by_col)
                q_col = mask_col.to(T.dtype) * torch.exp(
                    T - lp_col[cc].unsqueeze(0)
                )

                # dL/dS for this tile (see module docstring).
                G_t = grad_loss * half * (
                    inv_m * (p_row - q_row) + inv_n * (p_col - q_col)
                )

                # Accumulate projection-feature gradients chunk by chunk.
                grad_P[r0:r1] += G_t @ Q[c0:c1]
                grad_Q[c0:c1] += G_t.t() @ P[r0:r1]

        return (
            grad_P,
            grad_Q,
            None,  # pos_cols_by_row
            None,  # pos_rows_by_col
            None,  # m
            None,  # n
            None,  # cap
        )
